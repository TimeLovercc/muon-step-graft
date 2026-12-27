#!/usr/bin/env bash
# muon-step-graft Stage 1 on mmc for ONE frozen base (prereg/stage1_prereg.md). Self-contained recipe: paths, base and caps are
# fixed here; every GPU mode needs a fresh sv1 GO naming the cards (GPUS=2,3 ...), never GPU 0.
#   --precheck  CPU only (CUDA_VISIBLE_DEVICES=""): uv env, downloads (base snapshot into the HF cache on /data, MetaMathQA and two
#               tokenizers into WORK on /home), rebuild + sha-check the 100k subset, precheck.py (env, data, shrunken-model step,
#               multi-step reference check), guard_selftest.py (process-tree guard on Linux)
#   --freeze    write prereg/frozen_manifest.json (base, sha256 of every scripts/*.py and of all of them, train-level code sha,
#               launcher, uv.lock and training-data sha); commit it with the prereg (GPU stages refuse an uncommitted or dirty tree)
#   --smoke     6 arms x 20 steps (graft_s 110) + base evals on 8 clusters / 20 docs, one card            (budget 1.0 card-h)
#   --stageA    base full evals, A@2e-5 and B@5e-5 seed 0, ruler gate + phase-1 projection           (budget min(6, 0.2 CAP))
#   --phase1    sv0 G2 gate: matrix-lr sweeps, aux-lr sweeps, seeds 1-2 at equal-aux and tuned-aux cells; exit 7 = gate failed
#   --phase2    graft arms C, D, E, S (3 lrs + registered extension) and the seeds gate.json fixed, then the readout
#   --readout   readout.py full + pareto (CPU)
#   --sweep     after a crash: kill whatever still carries this WORK dir's marker and charge orphan time; launches nothing
# GPU modes run under setsid + timeout (TERM, KILL 120 s later); on normal end or on TERM/INT/HUP to this script the whole
# process group is killed and one GPU_RELEASE line is printed (group left, our compute apps on the assigned cards); exit 12 if
# anything of ours is left. touch $WORK/outputs/STOP yields at the next segment boundary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE=olmo2-1b
WORK=/home/zzg5107/muon_step_graft_work/$BASE
OUT="$WORK/outputs"
DATA="$WORK/data"
CAP=40
HARD_TIMEOUT_H=34
MODE="$1"
mkdir -p "$OUT" "$DATA"
cd "$ROOT"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export UV_PROJECT_ENVIRONMENT=/home/zzg5107/muon_step_graft_work/venv UV_CACHE_DIR=/home/zzg5107/muon_step_graft_work/uv_cache

fetch() {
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

prechecks_passed() {
  test -f "$DATA/precheck_report.json"
  uv run --locked python -I -c "import json, sys; r = json.load(open('$DATA/guard_selftest.json')); sys.exit(0 if r['all_pass'] and r['platform'] == 'linux' else 1)"
}

gpu_release() {  # $1 = process-group id of the setsid'd runner, $2 = exit code so far; never fails, always prints one line
  set +e
  local left apps qrc
  left=$(pgrep -g "$1" | wc -l)
  apps=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    if [ -r "/proc/$p/environ" ] && tr '\0' '\n' < "/proc/$p/environ" | grep -qx "GRAFT_RUNNER_OUT=$OUT"; then echo "$p"; fi
  done | wc -l)
  nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader > /dev/null 2>&1
  qrc=$?
  local rc=$2
  if [ "$left" -ne 0 ] || [ "$apps" -ne 0 ]; then rc=12; fi
  echo "GPU_RELEASE base=$BASE mode=$MODE gpus=$GPUS group_left=$left our_compute_apps=$apps query_rc=$qrc exit=$rc at=$(TZ=America/New_York date '+%F %T %Z')"
  return "$rc"
}

kill_group() {  # $1 = process-group id: TERM, 30 s grace for the runner's own shutdown, then KILL
  kill -TERM -- "-$1" 2>/dev/null
  for _ in $(seq 30); do pgrep -g "$1" > /dev/null || return 0; sleep 1; done
  kill -KILL -- "-$1" 2>/dev/null
  sleep 2
}

case "$MODE" in
  --precheck)
    uv lock && uv sync --locked
    fetch
    CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/precheck.py "$BASE" "$DATA/train.jsonl" "$DATA/MetaMathQA-395K.json"
    rm -rf "$OUT/guard_selftest_work"
    CUDA_VISIBLE_DEVICES="" uv run --locked python -I scripts/guard_selftest.py "$OUT/guard_selftest_work" "$DATA/guard_selftest.json"
    ;;
  --freeze)
    uv run --locked python -I -c "
import glob, hashlib, json, os, time
h = hashlib.sha256()
for f in sorted(glob.glob('scripts/*.py')):
    h.update(os.path.basename(f).encode() + b'\0' + open(f, 'rb').read())
code = hashlib.sha256(b''.join(open('scripts/' + f, 'rb').read() for f in ('train.py', 'optim_graft.py', 'bases.py'))).hexdigest()
fs = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
json.dump({'base': '$BASE', 'scripts_sha': h.hexdigest(), 'code_sha': code,
           'file_sha': {os.path.basename(f): fs(f) for f in sorted(glob.glob('scripts/*.py'))},
           'launcher_sha': fs('bash/run_stage1.sh'), 'uv_lock_sha': fs('uv.lock'), 'data_sha': fs('$DATA/train.jsonl'),
           'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}, open('prereg/frozen_manifest.json', 'w'), indent=1)
print(open('prereg/frozen_manifest.json').read())
"
    ;;
  --smoke|--stageA|--phase1|--phase2|--readout|--sweep)
    prechecks_passed
    : "${GPUS:?set GPUS to the card indices sv1 assigned}"
    case ",$GPUS," in *,0,*) echo "GPU 0 is never used"; exit 2 ;; esac
    STAGE="${MODE#--}"
    set +e
    BASE_MODEL_DIR="$(cat "$DATA/base_model_dir.txt")" setsid timeout -s TERM -k 120 "${HARD_TIMEOUT_H}h" \
      uv run --locked python -I scripts/queue_runner.py "$STAGE" --base "$BASE" --out "$OUT" --data "$DATA/train.jsonl" \
      --gpus "$GPUS" --cap_card_h "$CAP" &
    PGID=$!
    trap 'kill_group "$PGID"; gpu_release "$PGID" 143; exit $?' TERM INT HUP
    wait "$PGID"
    RC=$?
    trap - TERM INT HUP
    kill_group "$PGID"
    gpu_release "$PGID" "$RC"
    exit $?
    ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
